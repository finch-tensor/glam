import re

from glam.executor import CORE_STATIC_WITH_OPT_PIPELINE
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Alias,
    Einsum,
    IfElse,
    While,
    FunctionCall,
)
from glam.passes.core_analyze.liveness_analysis import get_variables_in_expr
from glam.passes.core_analyze.duplicate_constructors import (
    DuplicateConstructorAnalysisPass,
)
from glam.passes.core_optimize.duplicate_constructor_elimination import (
    DuplicateConstructorElimination,
)
from glam.passes.passes import GlamPassContext, run_pipeline

MATRIX = "Tensor(Dense(SparseList(Element(Inf))))"
VECTOR = "Tensor(Dense(Element(Inf)))"
COUNT = "Scalar(0.0)"
# The formats of the aliases the statements of a test may create.
FORMATS = {
    "X": VECTOR,
    "Y": VECTOR,
    "G_T1": MATRIX,
    "G_T2": MATRIX,
    "d1": COUNT,
    "d2": COUNT,
}
PIPELINE = (DuplicateConstructorAnalysisPass(), DuplicateConstructorElimination())


def _eliminate(statements: str, formats: dict[str, str] = {}):
    """The function of G, A, and c with the given statements, before and
    after the duplicate constructors are eliminated. formats overrides the
    formats of FORMATS."""
    created = dict.fromkeys(re.findall(r"(\w+) = ", statements))
    declarations = "".join(
        f"{name}: {formats.get(name, FORMATS[name])}\n" for name in created
    )
    function, parsed = GlamParser().parse_glam(
        f"function f(G, A, c)\n{statements}\nend\n"
        f"G: {MATRIX}\nA: {VECTOR}\nc: Scalar(false)\n{declarations}"
    )
    context = GlamPassContext(function, parsed)
    return function, run_pipeline(PIPELINE, function, context)


def _flatten(bodies):
    for body in bodies:
        match body:
            case While(_, loop_bodies):
                yield from _flatten(loop_bodies)
            case IfElse(_, if_bodies, else_bodies):
                yield from _flatten(if_bodies)
                yield from _flatten(else_bodies)
            case _:
                yield body


def _constructors(function, name):
    return [
        body.tns
        for body in _flatten(function.body.bodies)
        if isinstance(body, FunctionCall) and body.name.val == name
    ]


def _reads(function, alias):
    return [
        body
        for body in _flatten(function.body.bodies)
        if isinstance(body, Einsum) and alias in get_variables_in_expr(body.arg)
    ]


def test_second_transpose_is_removed_and_its_reads_read_the_first():
    _, eliminated = _eliminate(
        """
        G_T1 = transpose(G)
        G_T2 = transpose(G)
        nG0 = size(G, 0)
        X = Tensor(nG0[])
        X[j] min= A[i] + G_T1[j, i]
        nG_T20 = size(G_T2, 0)
        Y = Tensor(nG_T20[])
        Y[j] min= A[i] + G_T2[j, i]
        return X, Y
        """
    )
    assert _constructors(eliminated, "transpose") == [Alias("G_T1")]
    assert "G_T2" not in str(eliminated)
    assert len(_reads(eliminated, Alias("G_T1"))) == 2


def test_duplicate_stored_count_is_removed():
    _, eliminated = _eliminate(
        """
        d1 = stored(G, 1)
        d2 = stored(G, 1)
        nG0 = size(G, 0)
        X = Tensor(nG0[])
        X[i] = A[i] + d1[]
        nG0 = size(G, 0)
        Y = Tensor(nG0[])
        Y[i] = A[i] + d2[]
        return X, Y
        """
    )
    assert _constructors(eliminated, "stored") == [Alias("d1")]
    assert "d2" not in str(eliminated)


def test_stored_counts_of_different_levels_stay():
    function, eliminated = _eliminate(
        """
        d1 = stored(G, 0)
        d2 = stored(G, 1)
        return d1, d2
        """
    )
    assert eliminated == function


def test_constructor_of_a_redefined_argument_stays():
    function, eliminated = _eliminate(
        """
        G_T1 = transpose(G)
        G[i, j] = G_T1[j, i]
        G_T2 = transpose(G)
        nG0 = size(G, 0)
        X = Tensor(nG0[])
        X[j] min= A[i] + G_T2[j, i]
        return X
        """
    )
    assert eliminated == function


def test_constructors_in_different_branches_stay():
    function, eliminated = _eliminate(
        """
        if c[]
            G_T1 = transpose(G)
            nG0 = size(G, 0)
            X = Tensor(nG0[])
            X[j] min= A[i] + G_T1[j, i]
        else
            G_T2 = transpose(G)
            nG0 = size(G, 0)
            X = Tensor(nG0[])
            X[j] min= A[i] + G_T2[j, i]
        end
        return X
        """
    )
    assert eliminated == function


def test_constructor_in_a_branch_after_one_before_it_is_removed():
    _, eliminated = _eliminate(
        """
        G_T1 = transpose(G)
        nG0 = size(G, 0)
        X = Tensor(nG0[])
        X[j] min= A[i] + G_T1[j, i]
        if c[]
            G_T2 = transpose(G)
            X[j] min= A[i] + G_T2[j, i]
        end
        return X
        """
    )
    assert _constructors(eliminated, "transpose") == [Alias("G_T1")]


def test_constructors_of_different_formats_stay():
    function, eliminated = _eliminate(
        """
        G_T1 = transpose(G)
        G_T2 = transpose(G)
        nG0 = size(G, 0)
        X = Tensor(nG0[])
        X[j] min= A[i] + G_T1[j, i] + G_T2[j, i]
        return X
        """,
        formats={"G_T2": "Tensor(Dense(SparseList(Element(0.0))))"},
    )
    assert eliminated == function


def test_returned_duplicate_stays():
    function, eliminated = _eliminate(
        """
        d1 = stored(G)
        d2 = stored(G)
        return d1, d2
        """
    )
    assert eliminated == function


BELLMAN_FORD = """
function bellman_ford(G, source)
    nG0 = size(G, 0)
    D = Tensor(nG0[])
    P = Tensor(nG0[])
    D_new = Tensor(nG0[])
    D_prev = Tensor(nG0[])

    D[i] = Inf
    D[source[]] = 0.0
    t[] = 0
    changed[] = true
    while changed[] and t[] < nG0[]
        D_prev[i] = D[i]
        D_new[j] min= D[i] + G[i, j]
        D[i] = min(D_new[i], D[i])
        changed[] or= D[i] != D_prev[i]
        t[] = t[] + 1
    end

    # Negative cycle check
    if changed[]
        D[i] = -1
        return D, P
    end

    # Compute parents
    I = diagonal(nG0[])
    P[j] argmin= D[i] + where(I[i, j], Inf, G[i, j])
    P[source[]] = -1
    return D, P
end

G: Tensor(Dense(SparseList(Element(Inf))))
source: Scalar(0)
t: Scalar(0)
changed: Scalar(false)
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
D_prev: Tensor(Dense(Element(Inf)))
P: Tensor(Dense(Element(-1)))
I: Tensor(Dense(SparseList(Element(false))))
nG0: Scalar(0)
"""


def test_optimized_bellman_ford_transposes_g_once():
    function, formats = GlamParser().parse_glam(BELLMAN_FORD)
    context = GlamPassContext(function, formats)
    optimized = run_pipeline(CORE_STATIC_WITH_OPT_PIPELINE, function, context)
    assert len(_constructors(optimized, "transpose")) == 1
