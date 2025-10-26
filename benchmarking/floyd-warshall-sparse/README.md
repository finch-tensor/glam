Sparse graphs with large diameters need to run for a larger number of iterations and with each iteration the graph becomes more dense and thats where active set optimization thrives

This should hopefully work for SCC as well

You should work out an example of how in road networks floyd warshall makes the graph more and more dense
while active set allows it to remain somewhat sparse using a diagram in the paper. 

------
[Floyd Warshall] Benchmark results for DIMACS10/luxembourg_osm(15000, 20000) (time taken(s))
fw_as_2d: 1.415035064
fw_base: 3.963816814
------
------
[Floyd Warshall] Correctness Check for DIMACS10/luxembourg_osm(15000, 20000)
[FW-2D-Sparse | t=1] Graph Density: 0.0005822070938741665
[FW-2D-Sparse | t=2] Graph Density: 0.0003720911486568913
[FW-2D-Sparse | t=3] Graph Density: 0.0007168332380314579
[FW-2D-Sparse | t=4] Graph Density: 0.001315713661906691
[FW-2D-Sparse | t=5] Graph Density: 0.002203918344505464
[FW-2D-Sparse | t=6] Graph Density: 0.003366093427985069
[FW-2D-Sparse | t=7] Graph Density: 0.004437025012513994
[FW-2D-Sparse | t=8] Graph Density: 0.003870291728496932
[FW-2D-Sparse | t=9] Graph Density: 0.0011332266640053314
[FW-2D-Sparse | t=10] Graph Density: 4.398240527859235e-6
[FW-Base-Sparse | t=1] Graph Density: 0.0005822070938741665
[FW-Base-Sparse | t=2] Graph Density: 0.0009542982425310579
[FW-Base-Sparse | t=3] Graph Density: 0.0016711314805625157
[FW-Base-Sparse | t=4] Graph Density: 0.0029868451424692067
[FW-Base-Sparse | t=5] Graph Density: 0.005190763486974671
[FW-Base-Sparse | t=6] Graph Density: 0.00855685691495974
[FW-Base-Sparse | t=7] Graph Density: 0.012993881927473734
[FW-Base-Sparse | t=8] Graph Density: 0.016864173655970666
[FW-Base-Sparse | t=9] Graph Density: 0.017997400319975997
[FW-Base-Sparse | t=10] Graph Density: 0.018001798560503855
fw_base: [Correct=true]
[FW-2D-Sparse | t=1] Graph Density: 0.0005822070938741665
[FW-2D-Sparse | t=2] Graph Density: 0.0003720911486568913
[FW-2D-Sparse | t=3] Graph Density: 0.0007168332380314579
[FW-2D-Sparse | t=4] Graph Density: 0.001315713661906691
[FW-2D-Sparse | t=5] Graph Density: 0.002203918344505464
[FW-2D-Sparse | t=6] Graph Density: 0.003366093427985069
[FW-2D-Sparse | t=7] Graph Density: 0.004437025012513994
[FW-2D-Sparse | t=8] Graph Density: 0.003870291728496932
[FW-2D-Sparse | t=9] Graph Density: 0.0011332266640053314
[FW-2D-Sparse | t=10] Graph Density: 4.398240527859235e-6
fw_as_2d: [Correct=true]
------
------
[Floyd Warshall] Benchmark results for DIMACS10/luxembourg_osm(15000, 23000) (time taken(s))
fw_as_2d: 4.248465695
fw_base: 13.284801425
------
------
[Floyd Warshall] Correctness Check for DIMACS10/luxembourg_osm(15000, 23000)
[FW-2D-Sparse | t=1] Graph Density: 0.00036639277108234234
[FW-2D-Sparse | t=2] Graph Density: 0.00023784678458749713
[FW-2D-Sparse | t=3] Graph Density: 0.00046422768582498616
[FW-2D-Sparse | t=4] Graph Density: 0.0008723444002695514
[FW-2D-Sparse | t=5] Graph Density: 0.0015030929532758536
[FW-2D-Sparse | t=6] Graph Density: 0.0023921206824525014
[FW-2D-Sparse | t=7] Graph Density: 0.0031347162719520703
[FW-2D-Sparse | t=8] Graph Density: 0.00288930887763514
[FW-2D-Sparse | t=9] Graph Density: 0.0012107597911340947
[FW-2D-Sparse | t=10] Graph Density: 1.7183203930529805e-6
[FW-Base-Sparse | t=1] Graph Density: 0.00036639277108234234
[FW-Base-Sparse | t=2] Graph Density: 0.0006042395556698395
[FW-Base-Sparse | t=3] Graph Density: 0.0010684672414948257
[FW-Base-Sparse | t=4] Graph Density: 0.001940811641764377
[FW-Base-Sparse | t=5] Graph Density: 0.0034439045950402304
[FW-Base-Sparse | t=6] Graph Density: 0.005836025277492732
[FW-Base-Sparse | t=7] Graph Density: 0.008970741549444801
[FW-Base-Sparse | t=8] Graph Density: 0.011860050427079941
[FW-Base-Sparse | t=9] Graph Density: 0.013070810218214038
[FW-Base-Sparse | t=10] Graph Density: 0.01307252853860709
fw_base: [Correct=true]
[FW-2D-Sparse | t=1] Graph Density: 0.00036639277108234234
[FW-2D-Sparse | t=2] Graph Density: 0.00023784678458749713
[FW-2D-Sparse | t=3] Graph Density: 0.00046422768582498616
[FW-2D-Sparse | t=4] Graph Density: 0.0008723444002695514
[FW-2D-Sparse | t=5] Graph Density: 0.0015030929532758536
[FW-2D-Sparse | t=6] Graph Density: 0.0023921206824525014
[FW-2D-Sparse | t=7] Graph Density: 0.0031347162719520703
[FW-2D-Sparse | t=8] Graph Density: 0.00288930887763514
[FW-2D-Sparse | t=9] Graph Density: 0.0012107597911340947
[FW-2D-Sparse | t=10] Graph Density: 1.7183203930529805e-6
fw_as_2d: [Correct=true]
------
------
[Floyd Warshall] Benchmark results for DIMACS10/luxembourg_osm(15000, 25000) (time taken(s))
fw_as_2d: 8.272839405
fw_base: 26.170665596
------
------
[Floyd Warshall] Correctness Check for DIMACS10/luxembourg_osm(15000, 25000)
[FW-2D-Sparse | t=1] Graph Density: 0.0002938712228167244
[FW-2D-Sparse | t=2] Graph Density: 0.00019180163775443275
[FW-2D-Sparse | t=3] Graph Density: 0.0003760647832826956
[FW-2D-Sparse | t=4] Graph Density: 0.0007119576013601519
[FW-2D-Sparse | t=5] Graph Density: 0.0012501499575069991
[FW-2D-Sparse | t=6] Graph Density: 0.0020594280937869616
[FW-2D-Sparse | t=7] Graph Density: 0.0028789641783746834
[FW-2D-Sparse | t=8] Graph Density: 0.0029881823336514466
[FW-2D-Sparse | t=9] Graph Density: 0.0020080183762445675
[FW-2D-Sparse | t=10] Graph Density: 0.0004495300894868017
[FW-Base-Sparse | t=1] Graph Density: 0.0002938712228167244
[FW-Base-Sparse | t=2] Graph Density: 0.0004856728605711572
[FW-Base-Sparse | t=3] Graph Density: 0.0008617376438538528
[FW-Base-Sparse | t=4] Graph Density: 0.0015736952452140047
[FW-Base-Sparse | t=5] Graph Density: 0.002823845202721004
[FW-Base-Sparse | t=6] Graph Density: 0.004883273296507965
[FW-Base-Sparse | t=7] Graph Density: 0.007762237474882649
[FW-Base-Sparse | t=8] Graph Density: 0.010750419808534094
[FW-Base-Sparse | t=9] Graph Density: 0.012758438184778663
[FW-Base-Sparse | t=10] Graph Density: 0.013207968274265465
fw_base: [Correct=true]
[FW-2D-Sparse | t=1] Graph Density: 0.0002938712228167244
[FW-2D-Sparse | t=2] Graph Density: 0.00019180163775443275
[FW-2D-Sparse | t=3] Graph Density: 0.0003760647832826956
[FW-2D-Sparse | t=4] Graph Density: 0.0007119576013601519
[FW-2D-Sparse | t=5] Graph Density: 0.0012501499575069991
[FW-2D-Sparse | t=6] Graph Density: 0.0020594280937869616
[FW-2D-Sparse | t=7] Graph Density: 0.0028789641783746834
[FW-2D-Sparse | t=8] Graph Density: 0.0029881823336514466
[FW-2D-Sparse | t=9] Graph Density: 0.0020080183762445675
[FW-2D-Sparse | t=10] Graph Density: 0.0004495300894868017
fw_as_2d: [Correct=true]
------
------
[Floyd Warshall] Benchmark results for DIMACS10/luxembourg_osm(15000, 27000) (time taken(s))
fw_as_2d: 15.841487525
fw_base: 49.52151733
------
------
[Floyd Warshall] Correctness Check for DIMACS10/luxembourg_osm(15000, 27000)
[FW-2D-Sparse | t=1] Graph Density: 0.00024571599007307124
[FW-2D-Sparse | t=2] Graph Density: 0.00016141754040008928
[FW-2D-Sparse | t=3] Graph Density: 0.0003188218608091578
[FW-2D-Sparse | t=4] Graph Density: 0.0006125229085949362
[FW-2D-Sparse | t=5] Graph Density: 0.0011164805788168599
[FW-2D-Sparse | t=6] Graph Density: 0.001962867286265711
[FW-2D-Sparse | t=7] Graph Density: 0.0030890129208394927
[FW-2D-Sparse | t=8] Graph Density: 0.003786257819625494
[FW-2D-Sparse | t=9] Graph Density: 0.0029465505544454358
[FW-2D-Sparse | t=10] Graph Density: 0.0008181969614911614
[FW-Base-Sparse | t=1] Graph Density: 0.00024571599007307124
[FW-Base-Sparse | t=2] Graph Density: 0.0004071335304731605
[FW-Base-Sparse | t=3] Graph Density: 0.0007259553912823183
[FW-Base-Sparse | t=4] Graph Density: 0.0013384782998772545
[FW-Base-Sparse | t=5] Graph Density: 0.002454958878694114
[FW-Base-Sparse | t=6] Graph Density: 0.004417826164959825
[FW-Base-Sparse | t=7] Graph Density: 0.007506839085799318
[FW-Base-Sparse | t=8] Graph Density: 0.011293096905424812
[FW-Base-Sparse | t=9] Graph Density: 0.014239647459870247
[FW-Base-Sparse | t=10] Graph Density: 0.015057844421361408
fw_base: [Correct=true]
[FW-2D-Sparse | t=1] Graph Density: 0.00024571599007307124
[FW-2D-Sparse | t=2] Graph Density: 0.00016141754040008928
[FW-2D-Sparse | t=3] Graph Density: 0.0003188218608091578
[FW-2D-Sparse | t=4] Graph Density: 0.0006125229085949362
[FW-2D-Sparse | t=5] Graph Density: 0.0011164805788168599
[FW-2D-Sparse | t=6] Graph Density: 0.001962867286265711
[FW-2D-Sparse | t=7] Graph Density: 0.0030890129208394927
[FW-2D-Sparse | t=8] Graph Density: 0.003786257819625494
[FW-2D-Sparse | t=9] Graph Density: 0.0029465505544454358
[FW-2D-Sparse | t=10] Graph Density: 0.0008181969614911614
fw_as_2d: [Correct=true]
------
------
[Floyd Warshall] Benchmark results for DIMACS10/luxembourg_osm(15000, 30000) (time taken(s))
fw_as_2d: 25.383801819
fw_base: 79.552745373
------
------
[Floyd Warshall] Correctness Check for DIMACS10/luxembourg_osm(15000, 30000)
[FW-2D-Sparse | t=1] Graph Density: 0.00019687597121772221
[FW-2D-Sparse | t=2] Graph Density: 0.00012975158810046844
[FW-2D-Sparse | t=3] Graph Density: 0.00025713904698422855
[FW-2D-Sparse | t=4] Graph Density: 0.0004967693174387001
[FW-2D-Sparse | t=5] Graph Density: 0.0009148113544202491
[FW-2D-Sparse | t=6] Graph Density: 0.001623134685939054
[FW-2D-Sparse | t=7] Graph Density: 0.0026280584694127074
[FW-2D-Sparse | t=8] Graph Density: 0.0032855885735875723
[FW-2D-Sparse | t=9] Graph Density: 0.002086326258337438
[FW-2D-Sparse | t=10] Graph Density: 0.0005236635092047126
[FW-Base-Sparse | t=1] Graph Density: 0.00019687597121772221
[FW-Base-Sparse | t=2] Graph Density: 0.00032662755931819063
[FW-Base-Sparse | t=3] Graph Density: 0.0005837666063024192
[FW-Base-Sparse | t=4] Graph Density: 0.0010805359237411193
[FW-Base-Sparse | t=5] Graph Density: 0.0019953472781613683
[FW-Base-Sparse | t=6] Graph Density: 0.0036184819641004225
[FW-Base-Sparse | t=7] Graph Density: 0.00624654043351313
[FW-Base-Sparse | t=8] Graph Density: 0.009532129007100702
[FW-Base-Sparse | t=9] Graph Density: 0.01161845526543814
[FW-Base-Sparse | t=10] Graph Density: 0.012142118774642854
fw_base: [Correct=true]
[FW-2D-Sparse | t=1] Graph Density: 0.00019687597121772221
[FW-2D-Sparse | t=2] Graph Density: 0.00012975158810046844
[FW-2D-Sparse | t=3] Graph Density: 0.00025713904698422855
[FW-2D-Sparse | t=4] Graph Density: 0.0004967693174387001
[FW-2D-Sparse | t=5] Graph Density: 0.0009148113544202491
[FW-2D-Sparse | t=6] Graph Density: 0.001623134685939054
[FW-2D-Sparse | t=7] Graph Density: 0.0026280584694127074
[FW-2D-Sparse | t=8] Graph Density: 0.0032855885735875723
[FW-2D-Sparse | t=9] Graph Density: 0.002086326258337438
[FW-2D-Sparse | t=10] Graph Density: 0.0005236635092047126
fw_as_2d: [Correct=true]
------
------
[Floyd Warshall] Benchmark results for DIMACS10/luxembourg_osm(15000, 35000) (time taken(s))
fw_as_2d: 87.522227444
fw_base: 289.272235437
------
------
[Floyd Warshall] Correctness Check for DIMACS10/luxembourg_osm(15000, 35000)
[FW-2D-Sparse | t=1] Graph Density: 0.00014820267936155714
[FW-2D-Sparse | t=2] Graph Density: 9.837016273780081e-5
[FW-2D-Sparse | t=3] Graph Density: 0.0001965703424743267
[FW-2D-Sparse | t=4] Graph Density: 0.000387921206909506
[FW-2D-Sparse | t=5] Graph Density: 0.0007492750706197504
[FW-2D-Sparse | t=6] Graph Density: 0.0014394960467965802
[FW-2D-Sparse | t=7] Graph Density: 0.002656789314426584
[FW-2D-Sparse | t=8] Graph Density: 0.004206584331050434
[FW-2D-Sparse | t=9] Graph Density: 0.0049739975878062255
[FW-2D-Sparse | t=10] Graph Density: 0.002555984395170522
[FW-2D-Sparse | t=11] Graph Density: 3.249175074369625e-5
[FW-Base-Sparse | t=1] Graph Density: 0.00014820267936155714
[FW-Base-Sparse | t=2] Graph Density: 0.00024657284209935793
[FW-Base-Sparse | t=3] Graph Density: 0.0004431431845736847
[FW-Base-Sparse | t=4] Graph Density: 0.0008310643914831907
[FW-Base-Sparse | t=5] Graph Density: 0.001580339462102941
[FW-Base-Sparse | t=6] Graph Density: 0.0030198355088995213
[FW-Base-Sparse | t=7] Graph Density: 0.005676624823326105
[FW-Base-Sparse | t=8] Graph Density: 0.00988320915437654
[FW-Base-Sparse | t=9] Graph Density: 0.014857206742182764
[FW-Base-Sparse | t=10] Graph Density: 0.017413191137353286
[FW-Base-Sparse | t=11] Graph Density: 0.017445682888096982
fw_base: [Correct=true]
[FW-2D-Sparse | t=1] Graph Density: 0.00014820267936155714
[FW-2D-Sparse | t=2] Graph Density: 9.837016273780081e-5
[FW-2D-Sparse | t=3] Graph Density: 0.0001965703424743267
[FW-2D-Sparse | t=4] Graph Density: 0.000387921206909506
[FW-2D-Sparse | t=5] Graph Density: 0.0007492750706197504
[FW-2D-Sparse | t=6] Graph Density: 0.0014394960467965802
[FW-2D-Sparse | t=7] Graph Density: 0.002656789314426584
[FW-2D-Sparse | t=8] Graph Density: 0.004206584331050434
[FW-2D-Sparse | t=9] Graph Density: 0.0049739975878062255
[FW-2D-Sparse | t=10] Graph Density: 0.002555984395170522
[FW-2D-Sparse | t=11] Graph Density: 3.249175074369625e-5
fw_as_2d: [Correct=true]
------