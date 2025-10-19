import matplotlib.pyplot as plt

x_axis = [0.000093, 0.00017, 0.0034, 0.0049, 0.011]
base_y_axis = [2.25, 7.28, 1.28, 1.22, 4.5]
as_1d_y_axis = [1.51, 7.25, 2.23, 6.67, 13.96]

plt.plot(x_axis, base_y_axis, label='Base')
plt.plot(x_axis, as_1d_y_axis, label='1D AS')

plt.ylabel("Time Taken (s)")
plt.xlabel("Graph Density")
plt.title(f"Running time for FW with increasing graph density")
plt.show()