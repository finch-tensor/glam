import ast
import math
import finch as ft
import numpy as np
import pytest
from scipy.sparse.csgraph import shortest_path

from glam.frontend.parser import (
    glam_function_to_python_ast,
    glam_function_to_python_function,
    parse_glam_function,
)
from glam.optimize import active_set_optimization


def bellman_ford(G, n, xp, source=0):
    D = xp.full(n, math.inf)
    D[source] = 0.0
    t = 0
    while t < n:
        D = xp.min(xp.expand_dims(D, 1) + G, axis=0)
        t += 1
    return D


def bellman_ford_activeset(G, n, xp, source=0):
    active_sets_have_values = True
    D = xp.full(n, math.inf)
    active_D = xp.full(n, True, dtype=bool)
    D[source] = 0.0
    t = 0
    while t < n and active_sets_have_values:
        D_old = D
        D = xp.minimum(D, xp.min(xp.expand_dims(xp.where(active_D, D, math.inf), 1) + G, axis=0))
        t = t + 1
        active_D = D != D_old
        active_sets_have_values = xp.any(active_D)
    return D


@pytest.fixture
def sample_graph():
    """6-node weighted directed adjacency matrix fixture."""
    inf = np.inf
    return np.array([
        [0.0, 4.0, 2.0, inf, inf, inf],
        [inf, 0.0, inf, 10.0, inf, inf],
        [inf, 1.0, 0.0, inf, 3.0, inf],
        [inf, inf, inf, 0.0, inf, 11.0],
        [inf, inf, inf, 4.0, 0.0, 8.0],
        [inf, inf, inf, inf, inf, 0.0],
    ])


@pytest.mark.parametrize("input_fn,expected_fn", [(bellman_ford, bellman_ford_activeset)])
def test_bellman_ford_converts_to_active_set(input_fn, expected_fn):
    """
    Test that standard Bellman-Ford converts into the active-set version
    by parsing the active-set reference function and comparing the ASTs.
    """
    # Parse input function and apply active set optimization
    glam_fn = parse_glam_function(input_fn)
    opt_glam = active_set_optimization(glam_fn)

    # Parse reference active-set function
    expected_glam = parse_glam_function(expected_fn)

    # Compare Glam IR AST bodies
    assert opt_glam.body == expected_glam.body

    # Also compare generated Python ASTs
    opt_py_ast = glam_function_to_python_ast(opt_glam)
    expected_py_ast = glam_function_to_python_ast(expected_glam)
    assert ast.unparse(opt_py_ast) == ast.unparse(expected_py_ast).replace(
        expected_fn.__name__, input_fn.__name__
    )


@pytest.mark.parametrize("source_idx", [0, 1, 2, 3, 4])
def test_numerical_correctness(sample_graph, source_idx):
    """
    Test that executing the converted active-set Bellman-Ford
    produces numerically identical shortest path distances to SciPy across sources.
    """
    n = len(sample_graph)

    glam_fn = parse_glam_function(bellman_ford)
    opt_glam = active_set_optimization(glam_fn)
    opt_fn = glam_function_to_python_function(opt_glam)

    res = opt_fn(sample_graph, n, ft, source=source_idx)
    scipy_res = shortest_path(sample_graph, method="BF", indices=source_idx)

    np.testing.assert_allclose(ft.to_numpy(res), scipy_res)
