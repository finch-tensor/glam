import ast
import numpy as np
import finch as ft
from scipy.sparse.csgraph import shortest_path

from glam import compile
from glam.frontend.dataflow import insert_lazy_and_compute
from glam.frontend.parser import (
    glam_function_to_python_ast,
    parse_glam_function,
)


@compile
def bellman_ford(G, n, source=0):
    D = np.full(n, np.inf)
    D[source] = 0.0
    t = 0
    while t < n:
        D = np.minimum(D, np.min(D[:, None] + G, axis=0))
        t += 1
    return D


# 6-node weighted directed graph
inf = np.inf
large_adj_matrix = np.array([
    #  0    1    2    3    4    5
    [0.0, 4.0, 2.0, inf, inf, inf],  # 0
    [inf, 0.0, inf, 10.0, inf, inf],  # 1
    [inf, 1.0, 0.0, inf, 3.0, inf],  # 2
    [inf, inf, inf, 0.0, inf, 11.0],  # 3
    [inf, inf, inf, 4.0, 0.0, 8.0],  # 4
    [inf, inf, inf, inf, inf, 0.0],  # 5
])

if __name__ == "__main__":
    def bellman_ford_raw(G, n, source=0):
        D = np.full(n, np.inf)
        D[source] = 0.0
        t = 0
        while t < n:
            D = np.minimum(D, np.min(D[:, None] + G, axis=0))
            t += 1
        return D

    transformed = insert_lazy_and_compute(parse_glam_function(bellman_ford_raw))
    print("=== Transformed AST ===")
    print(ast.unparse(glam_function_to_python_ast(transformed)))
    print("=======================\n")

    n = len(large_adj_matrix)
    source = 0

    print(f"Adjacency Matrix ({n}x{n}):")
    print(large_adj_matrix)

    bf_result = bellman_ford(large_adj_matrix, n, source=source)
    bf_result_np = ft.to_numpy(bf_result)
    print(f"\nBellman-Ford (source {source}): {bf_result_np}")

    scipy_bf = shortest_path(large_adj_matrix, method="BF", indices=source)
    print(f"SciPy reference:               {scipy_bf}")

    np.testing.assert_allclose(bf_result_np, scipy_bf)
    print("\nVerification successful: Compiled Bellman-Ford matches SciPy exactly!")
