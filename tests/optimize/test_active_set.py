import math

import finch
import numpy as np
import pytest
from finch.algebra import ffuncs
from scipy.sparse.csgraph import shortest_path

from glam.executor import GlamExecutor
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Access,
    Alias,
    Break,
    Call,
    CustomConstructor,
    Einsum,
    IfElse,
    Index,
    Allocation,
    Literal,
    While,
)
from glam.ir.formats import fiber_ftype, scalar
from glam.passes.core_analyze.loop_analysis import LoopAnalysisPass
from glam.passes.core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from glam.passes.core_normalize.scalar_expr_hoisting import ScalarExprHoisting
from glam.passes.core_optimize import active_set
from glam.passes.core_optimize.active_set import MASKED_COPY_THRESHOLD, ActiveSetPass
from glam.passes.core_optimize.loop_invariant_code_motion import (
    LoopInvariantCodeMotion,
)
from glam.passes.passes import GlamPassContext, run_pipeline
from finch.compile import size

BELLMAN_FORD = """
function bellman_ford_standard(G, max_iter)
    D = Tensor(size(G, 0))
    D[0] = 0.0
    t[] = 0
    while t[] < max_iter[]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
    end
    return D
end

G: Tensor(Dense(Dense(Element(0.0))))
D: Tensor(Dense(Element(Inf)))
max_iter: Scalar(0)
t: Scalar(0)
"""

DENSE_INF = fiber_ftype(("Dense",), np.float64(math.inf))
SPARSE_INF = fiber_ftype(("SparseByteMap",), np.float64(math.inf))
VECTOR_INF = "Tensor(Dense(Element(Inf)))"
SCALAR = "Scalar(0)"


def _program(body: str, **formats: str) -> str:
    """A function of the matrix G and the scalars n and iters, whose body
    defines the counter t and the aliases of formats."""
    declarations = "".join(f"{name}: {fmt}\n" for name, fmt in formats.items())
    return (
        f"function f(G, n, iters)\n{body}\nend\n"
        "G: Tensor(Dense(Dense(Element(0.0))))\n"
        f"n: {SCALAR}\niters: {SCALAR}\nt: {SCALAR}\n"
        f"{declarations}"
    )


def _active_set(source: str, hoist: bool = True):
    """The hoisted function of source, its rewrite with active sets, and the
    formats of the aliases of the rewrite. hoist moves the creations of the
    rewrite out of loops."""
    function, formats = GlamParser().parse_glam(source)
    context = GlamPassContext(function, formats)
    function = ScalarExprHoisting().run(function, context)
    passes = (LoopAnalysisPass(), LoopDependenceAnalysisPass(), ActiveSetPass())
    if hoist:
        passes = (*passes, LoopInvariantCodeMotion())
    rewritten = run_pipeline(passes, function, context)
    return function, rewritten, context.formats


def _copied(copy):
    """The prev alias a copy chosen between its masked and plain form writes."""
    assert isinstance(copy, IfElse)
    (masked,), (plain,) = copy.if_bodies, copy.else_bodies
    assert masked.tns == plain.tns
    return plain.tns


def _loop(function):
    return next(body for body in function.body.bodies if isinstance(body, While))


def _is_peeled(body):
    """Return whether body is the loop that runs a peeled iteration once."""
    return isinstance(body, While) and body.bodies[-1] == Break()


def _peeled(bodies):
    """Return the peeled iteration and the loop of the first peeled loop in bodies."""
    peeled = next(body for body in bodies if _is_peeled(body))
    *iteration, loop, _ = peeled.bodies
    assert isinstance(loop, While) and peeled.cond == loop.cond
    return tuple(iteration), loop


def test_active_set_masks_bellman_ford():
    function, rewritten, formats = _active_set(BELLMAN_FORD)
    original = _loop(function)
    peeled, loop = _peeled(rewritten.body.bodies)
    D_i = Access(Alias("D"), (Index("i"),))
    D_j = Access(Alias("D"), (Index("j"),))
    G_ij = Access(Alias("G"), (Index("i"), Index("j")))

    # The peeled iteration initializes and copies D right before the unchanged
    # statement, and the other aliases of the rewrite are initialized after
    # it, as their creations are moved out of the loop.
    size_D = (Call(Literal(size), (Alias("D"), Literal(0))),)
    initialize_prev, copy_before, *rest = peeled
    prev = copy_before.tns
    assert prev.name.startswith("#D_prev")
    assert initialize_prev == Allocation(prev, size_D)
    assert formats[prev] == DENSE_INF
    assert copy_before == Einsum(Literal(ffuncs.overwrite), prev, (Index("i"),), D_i)
    *statements, init_active, init_result, init_masked, init_merged = rest
    assert tuple(statements) == original.bodies

    assert not any(isinstance(body, Allocation) for body in loop.bodies)
    (
        active,
        count_active,
        count_D,
        few_active,
        copy,
        active_result,
        masked,
        merge,
        copy_back,
        *_,
    ) = loop.bodies
    for initialize, alias in (
        (init_active, active.tns),
        (init_result, active_result.tns),
        (init_masked, masked.tns),
        (init_merged, merge.tns),
    ):
        assert initialize == Allocation(alias, size_D)
    # The active set is sparse, so it stores only the entries of D that changed.
    assert formats[active.tns] == SPARSE_INF
    for alias in (active_result.tns, masked.tns, merge.tns):
        assert formats[alias] == DENSE_INF
    inf, zero = Literal(math.inf), Literal(0)
    assert active.idxs == (Index("i"),)
    assert active.arg == Call(
        Literal(ffuncs.where),
        (Call(Literal(ffuncs.ne), (Access(prev, (Index("i"),)), D_i)), zero, inf),
    )
    # When few entries of D changed, only those are copied, and otherwise all
    # of D is.
    A_i = Access(active.tns, (Index("i"),))
    assert count_active == CustomConstructor(
        count_active.tns, Literal("stored"), (active.tns,)
    )
    assert count_D == CustomConstructor(count_D.tns, Literal("stored"), (Alias("D"),))
    assert few_active == Einsum(
        Literal(ffuncs.overwrite),
        few_active.tns,
        (),
        Call(
            Literal(ffuncs.le),
            (
                Access(count_active.tns, ()),
                Call(
                    Literal(ffuncs.mul),
                    (Literal(MASKED_COPY_THRESHOLD), Access(count_D.tns, ())),
                ),
            ),
        ),
    )
    masked_copy = Einsum(
        Literal(ffuncs.overwrite),
        prev,
        (Index("i"),),
        Call(
            Literal(ffuncs.where),
            (Call(Literal(ffuncs.ne), (A_i, inf)), D_i, Access(prev, (Index("i"),))),
        ),
    )
    plain_copy = Einsum(Literal(ffuncs.overwrite), prev, (Index("i"),), D_i)
    assert copy == IfElse(Access(few_active.tns, ()), (masked_copy,), (plain_copy,))

    # G is loop invariant, so only D is swapped for its active set.
    assert active_result.op == Literal(ffuncs.min)
    assert active_result.idxs == (Index("j"),)
    assert active_result.arg == Call(Literal(ffuncs.add), (A_i, G_ij))

    R_j = Access(active_result.tns, (Index("j"),))
    is_active = Call(Literal(ffuncs.ne), (R_j, inf))
    assert masked.op == Literal(ffuncs.min)
    assert masked.arg == Call(
        Literal(ffuncs.add),
        (Call(Literal(ffuncs.where), (is_active, zero, inf)), D_i, G_ij),
    )
    merged = merge.tns
    assert merged.name.startswith("#D_merged")
    assert merge == Einsum(
        Literal(ffuncs.overwrite),
        merged,
        (Index("j"),),
        Call(
            Literal(ffuncs.where),
            (is_active, Access(masked.tns, (Index("j"),)), D_j),
        ),
    )
    assert copy_back == Einsum(
        Literal(ffuncs.overwrite), Alias("D"), (Index("j"),), Access(merged, (Index("j"),))
    )


def test_active_set_masks_every_loop_dependent_operand():
    function, rewritten, _ = _active_set(
        """
        function f(n, iters)
            X = Tensor(n[])
            Y = Tensor(n[])
            Z[] = 0.0
            t[] = 0
            while t[] < iters[]
                Z[] += X[i] * Y[i]
                X[i] = min(X[i], 1.0)
                Y[i] = min(Y[i], 2.0)
                t[] = t[] + 1
            end
            return Z
        end

        X: Tensor(Dense(Element(1.0)))
        Y: Tensor(Dense(Element(2.0)))
        Z: Scalar(0.0)
        n: Scalar(0)
        iters: Scalar(0)
        t: Scalar(0)
        """,
    )

    peeled, loop = _peeled(rewritten.body.bodies)
    _, _, copy_x0, copy_y0, *_ = peeled
    assert [copy.arg for copy in (copy_x0, copy_y0)] == [
        Access(Alias("X"), (Index("i"),)),
        Access(Alias("Y"), (Index("i"),)),
    ]

    active_x, _, _, _, copy_x, active_y, _, _, _, copy_y, active_result, *_ = (
        loop.bodies
    )
    assert active_result.op == Literal(ffuncs.add)
    assert active_result.arg == Call(
        Literal(ffuncs.mul),
        (
            Access(active_x.tns, (Index("i"),)),
            Access(active_y.tns, (Index("i"),)),
        ),
    )
    assert _copied(copy_x) == copy_x0.tns and _copied(copy_y) == copy_y0.tns
    # val2 = 1 marks an active entry of the +/* semiring and val1 = 0 the rest.
    assert active_x.arg.args[1:] == (Literal(1), Literal(0))


def test_active_set_masks_matrix_operands():
    function, rewritten, formats = _active_set(
        _program(
            """
            X = Tensor(size(G, 0), size(G, 1))
            Z = Tensor(n[])
            X[i, j] = G[i, j]
            t[] = 0
            while t[] < iters[]
                Z[i] += X[i, j] * G[i, j]
                X[i, j] = min(X[i, j], 1.0)
                t[] = t[] + 1
            end
            return Z
            """,
            X="Tensor(Dense(Dense(Element(0.0))))",
            Z="Tensor(Dense(Element(0.0)))",
        ),
    )
    peeled, loop = _peeled(rewritten.body.bodies)
    initialize, copy = peeled[:2]
    assert copy.idxs == (Index("i"), Index("j"))
    assert copy.arg == Access(Alias("X"), (Index("i"), Index("j")))
    assert initialize == Allocation(
        copy.tns, (Call(Literal(size), (Alias("X"), Literal(0))), Call(Literal(size), (Alias("X"), Literal(1))))
    )
    assert formats[copy.tns] == fiber_ftype(("Dense", "Dense"), np.float64(0.0))
    active, *_, copy_in_loop = loop.bodies[:5]
    assert formats[active.tns] == fiber_ftype(
        ("Dense", "SparseByteMap"), np.int64(0)
    )
    assert _copied(copy_in_loop) == copy.tns


def test_active_set_copies_sparse_tensors_in_full():
    sparse = BELLMAN_FORD.replace(
        "D: Tensor(Dense(Element(Inf)))", "D: Tensor(SparseByteMap(Element(Inf)))"
    )
    _, rewritten, _ = _active_set(sparse)
    _, loop = _peeled(rewritten.body.bodies)
    statements = list(_statements(loop.bodies))
    # The copy into D_prev does not choose a masked copy.
    assert not any(isinstance(body, IfElse) for body in statements)
    assert not any(isinstance(body, CustomConstructor) for body in statements)
    D_i = Access(Alias("D"), (Index("i"),))
    assert any(
        isinstance(body, Einsum) and body.tns.name.startswith("#D_prev") and body.arg == D_i
        for body in statements
    )


def test_active_set_creates_aliases_above_the_statements_writing_them():
    _, rewritten, _ = _active_set(BELLMAN_FORD, hoist=False)
    _, loop = _peeled(rewritten.body.bodies)
    for initialize, statement in zip(loop.bodies, loop.bodies[1:]):
        if isinstance(initialize, Allocation):
            assert statement.tns == initialize.tns
    created = [body.tns for body in loop.bodies if isinstance(body, Allocation)]
    assert [alias.name.split("#")[1] for alias in created] == [
        "active",
        "active_result",
        "D_new",
        "D_merged",
    ]


def test_active_set_skips_non_semirings_and_statements_outside_loops():
    source = _program(
        """
        D = Tensor(n[])
        E = Tensor(n[])
        E[j] min= D[i] + G[i, j]
        t[] = 0
        while t[] < iters[]
            D[j] max= D[i] * G[i, j]
            t[] = t[] + 1
        end
        return D
        """,
        D=VECTOR_INF,
        E=VECTOR_INF,
    )
    function, rewritten, _ = _active_set(source)
    assert rewritten is function


def test_active_set_skips_in_place_updates():
    source = _program(
        """
        D = Tensor(n[])
        E = Tensor(n[])
        t[] = 0
        while t[] < iters[]
            D[i] min= D[i] + E[i]
            t[] = t[] + 1
        end
        return D
        """,
        D=VECTOR_INF,
        E="Tensor(Dense(Element(1.0)))",
    )
    function, rewritten, _ = _active_set(source)
    assert rewritten is function


def test_active_set_skips_statements_under_if_else():
    source = _program(
        """
        D = Tensor(n[])
        t[] = 0
        while t[] < iters[]
            if t[] > 0
                D[j] min= D[i] + G[i, j]
            end
            t[] = t[] + 1
        end
        return D
        """,
        D=VECTOR_INF,
    )
    function, rewritten, _ = _active_set(source)
    assert rewritten is function


def test_active_set_peels_the_innermost_loop():
    function, rewritten, _ = _active_set(
        _program(
            """
            D = Tensor(n[])
            s[] = 0
            while s[] < iters[]
                t[] = 0
                while t[] < iters[]
                    D[j] min= D[i] + G[i, j]
                    t[] = t[] + 1
                end
                s[] = s[] + 1
            end
            return D
            """,
            D=VECTOR_INF,
            s=SCALAR,
        ),
    )

    assert not _is_peeled(_loop(rewritten))
    peeled, _ = _peeled(_loop(rewritten).bodies)
    # The creation of D_prev is moved out of the outer loop too.
    assert peeled[0].tns.name.startswith("#D_prev")
    assert not isinstance(peeled[0], Allocation)


BELLMAN_FORD_EARLY_EXIT = """
function bellman_ford_early_exit(G, n)
    D = Tensor(size(G, 0))
    D[0] = 0.0
    D_old = Tensor(size(G, 0))
    t[] = 0
    while t[] < n[] - 1
        D_old[i] = D[i]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
        changed[] = false
        changed[] or= D[i] != D_old[i]
        if not changed[]
            break
        end
    end
    return D
end

G: Tensor(Dense(Dense(Element(0.0))))
D: Tensor(Dense(Element(Inf)))
D_old: Tensor(Dense(Element(Inf)))
n: Scalar(0)
t: Scalar(0)
changed: Scalar(false)
"""


def test_active_set_peels_loops_with_break_into_a_loop():
    function, rewritten, _ = _active_set(BELLMAN_FORD_EARLY_EXIT)

    # The peeled iteration runs in a loop that breaks after the original loop,
    # so its break skips the original loop.
    peeled, loop = _peeled(rewritten.body.bodies)
    assert loop.cond == _loop(function).cond
    assert any(isinstance(statement, Break) for statement in _statements(peeled))


def test_active_set_skips_loops_with_continue():
    source = _program(
        """
        D = Tensor(n[])
        t[] = 0
        while t[] < iters[]
            D[j] min= D[i] + G[i, j]
            t[] = t[] + 1
            if t[] > 1
                continue
            end
        end
        return D
        """,
        D=VECTOR_INF,
    )
    function, rewritten, _ = _active_set(source)
    assert rewritten is function


@pytest.mark.parametrize("use_interpreter", (True, False))
def test_executor_runs_active_set_bellman_ford_with_break(use_interpreter):
    rng = np.random.default_rng(0)
    n = 12
    weights = rng.uniform(1.0, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.7] = np.inf
    np.fill_diagonal(weights, 0.0)

    executor = GlamExecutor(
        BELLMAN_FORD_EARLY_EXIT, optimize=True, use_interpreter=use_interpreter
    )
    result = executor({"G": [finch.asarray(weights)], "n": [scalar(n)]})
    assert "active_result" in str(executor.core_program)
    expected = shortest_path(np.where(np.isinf(weights), 0.0, weights), indices=0)
    np.testing.assert_allclose(finch.to_numpy(result), expected)


@pytest.mark.parametrize("use_interpreter", (True, False))
def test_executor_runs_active_set_bellman_ford(use_interpreter):
    rng = np.random.default_rng(0)
    n = 12
    weights = rng.uniform(1.0, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.7] = np.inf
    np.fill_diagonal(weights, 0.0)

    executor = GlamExecutor(
        BELLMAN_FORD, optimize=True, use_interpreter=use_interpreter
    )
    G = finch.asarray(weights)
    result = executor({"G": [G], "max_iter": [scalar(n)]})
    # The rewrite ran, since the lowered program reads the active result.
    assert "active_result" in str(executor.core_program)
    expected = shortest_path(np.where(np.isinf(weights), 0.0, weights), indices=0)
    np.testing.assert_allclose(finch.to_numpy(result), expected)


@pytest.mark.parametrize("use_interpreter", (True, False))
@pytest.mark.parametrize("threshold", (0.0, 1.0))
def test_executor_runs_active_set_bellman_ford_with_each_copy(
    monkeypatch, threshold, use_interpreter
):
    """A threshold of 0 copies D_prev in full, and of 1 masks every copy."""
    monkeypatch.setattr(active_set, "MASKED_COPY_THRESHOLD", threshold)
    rng = np.random.default_rng(1)
    n = 12
    weights = rng.uniform(1.0, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.7] = np.inf
    np.fill_diagonal(weights, 0.0)

    executor = GlamExecutor(
        BELLMAN_FORD_EARLY_EXIT, optimize=True, use_interpreter=use_interpreter
    )
    result = executor({"G": [finch.asarray(weights)], "n": [scalar(n)]})
    expected = shortest_path(np.where(np.isinf(weights), 0.0, weights), indices=0)
    np.testing.assert_allclose(finch.to_numpy(result), expected)


def _statements(bodies):
    for body in bodies:
        yield body
        match body:
            case While(_, loop_bodies):
                yield from _statements(loop_bodies)
            case IfElse(_, if_bodies, else_bodies):
                yield from _statements(if_bodies)
                yield from _statements(else_bodies)


def test_active_set_peeled_statements_are_distinct():
    _, rewritten, _ = _active_set(
        _program(
            """
            D = Tensor(n[])
            E = Tensor(n[])
            s[] = 0
            t[] = 0
            while s[] < iters[]
                E[j] min= E[i] + G[i, j]
                t[] = 0
                while t[] < iters[]
                    D[j] min= D[i] + G[i, j]
                    t[] = t[] + 1
                end
                s[] = s[] + 1
            end
            return D
            """,
            D=VECTOR_INF,
            E=VECTOR_INF,
            s=SCALAR,
        )
    )
    statements = list(_statements(rewritten.body.bodies))
    # Both loops are peeled, so the inner loop appears in the outer peel too.
    assert sum(_is_peeled(statement) for statement in statements) == 3
    assert len({id(statement) for statement in statements}) == len(statements)
