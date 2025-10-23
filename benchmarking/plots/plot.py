import matplotlib.pyplot as plt

x_axis = [0.000093, 0.00017, 0.0034, 0.0049, 0.011]

# Floyd Warshall
# base_y_axis = [2.185517741, 6.988542202, 1.202452966, 1.248844111, 4.24443501]
# as_1d_y_axis = [1.782003172, 5.727197839, 0.932297051, 1.046162051, 2.786684878]
# as_2d_y_axis = [2.074386314, 4.243203003, 0.67719702, 1.011476791, 2.823534577]

# CC
# base_y_axis = [0.070632256, 0.239100623, 1.126553215, 4.944109792, 5.218576707]
# as_1d_y_axis = [0.179808641, 0.335698276, 0.931280661, 3.799055291, 5.155449681]
# as_2d_y_axis = [0.450348884, 0.617695415, 0.99793212, 4.195696697, 5.500844757]

# Transitive Reduction
# base_y_axis = [0.359532664, 0.750695571, 0.02039563, 0.008180734, 0.011402835]
# as_1d_y_axis = [0.04159656, 0.052076645, 0.001658241, 0.001051011, 0.000870723]
# as_2d_y_axis = [0.095144521, 0.088039032, 0.002800348, 0.001350612, 0.001278955]

# Transitive Closure
# base_y_axis = [0.056420665, 0.216112558, 1.037780399, 3.718695484, 4.616134277]
# as_1d_y_axis = [0.186241064, 0.324601753, 0.858137514, 3.429172454, 4.768143674]
# as_2d_y_axis = [0.42124155, 0.609114893, 0.926072304, 4.46420012, 4.783478419]

plt.plot(x_axis, base_y_axis, label='Base')
plt.plot(x_axis, as_1d_y_axis, label='1D AS')
plt.plot(x_axis, as_2d_y_axis, label='2D AS')

plt.legend(loc='upper right') 
plt.ylabel("Time Taken (s)")
plt.xlabel("Graph Density")
plt.title(f"[Transitive Closure] Running time with increasing graph density")
plt.show()